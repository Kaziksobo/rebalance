"""Pull the logger's day files from the Raspberry Pi: parse, plan, copy, verify."""

import contextlib
import gzip
import hashlib
import json
import re
import shutil
import zlib
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal, NamedTuple, cast

DAY_FILE_PATTERN: re.Pattern[str] = re.compile(r"\d{4}-\d{2}-\d{2}\.jsonl\.gz")
TEMP_SUFFIX = ".part"
MANIFEST_FILE_NAME = "SHA256SUMS"
COMPLETION_MARGIN_S = 600.0
STALE_STATUS_LIMIT_S = 600.0
SSH_OPTIONS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=10",
)
CONNECT_ATTEMPTS = 3
CONNECTION_TIMEOUT_S = 5.0  # how long one TCP connect to port 22 may take
CONNECT_RETRY_WAIT_S = 10.0  # Pause between attempts
SSH_TIMEOUT_S = 30.0
HASH_TIMEOUT_S = 120.0
SCP_TIMEOUT_S = 60.0 * 30
HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREACHABLE = 2


class PiCommandError(RuntimeError):
    """A command run on the Pi exited non-zero."""


class RunOutcome(NamedTuple):
    """The outcome of a run."""

    return_code: int
    stdout: str
    stderr: str


type Seconds = float

type Argv = list[str]
type Runner = Callable[[Argv, Seconds], RunOutcome]

type Host = str
type Port = int
type CanConnect = Callable[[Host, Port, Seconds], bool]

type Sleep = Callable[[Seconds], None]


class Config(NamedTuple):
    """Where to connect and where the day files live."""

    host: Host
    pi_dir: str
    local_dir: Path
    onedrive_dir: Path


class PiFile(NamedTuple):
    """A file on the Raspberry Pi."""

    name: str
    size: int
    mtime: int


class PiState(NamedTuple):
    """What the Pi reports: its clock, its day files and the logger's last success."""

    now: datetime
    files: list[PiFile]
    status_last_success: float | None


type HostCheck = Literal["ok", "unreachable", "ssh_failed"]

type Name = str
type Hash = str
type Manifest = dict[Name, Hash]


class DayPlan(NamedTuple):
    """What one completed day on the Pi still needs."""

    file: PiFile
    day: date
    need_laptop: bool
    need_onedrive: bool
    size_mismatch: bool


class VerifyResult(NamedTuple):
    """The result of checking a copied day file against the Pi."""

    size_ok: bool
    hash_ok: bool
    gzip_error: str | None


type Outcome = Literal["copied", "present", "failed", "skipped"]
# skipped means OneDrive was skipped because the laptop copy failed


class DayResult(NamedTuple):
    """What happened to one day in a run."""

    day: date
    laptop: Outcome
    onedrive: Outcome
    gzip_error: str | None
    error: str | None


class RunReport(NamedTuple):
    """Everything one run did and found."""

    host_check: HostCheck
    pi_now: datetime | None
    results: list[DayResult]
    size_mismatches: list[DayPlan]
    warnings: list[str]


class CopyResult(NamedTuple):
    """The result of copying a day file."""

    outcome: Outcome
    gzip_error: str | None
    error: str | None


def day_from_name(name: str) -> date | None:
    """Extract the date from a day file name.

    Args:
        name (str): The name of the day file, expected to be in the format
            YYYY-MM-DD.jsonl.gz.

    Returns:
        date | None: A date object representing the extracted date if the name matches
            the expected format, or None if it does not match or if the date is invalid.
    """
    # Match file name against DAY_FILE_PATTERN
    if not DAY_FILE_PATTERN.fullmatch(name):
        return None

    # Extract the date part from the file name and convert it to a date object
    try:
        return date.fromisoformat(name[:10])
    except ValueError:
        return None


def parse_listing(listing: str) -> list[PiFile]:
    """Parse a listing of day files into a list of PiFile objects.

    The listing is expected to be a string where each line contains the file name,
    size, and modification time (mtime) separated by whitespace. Lines that are blank
    or do not correspond to day files (as determined by the day_from_name function)
    are skipped. If a line does not have exactly three parts or if the size and mtime
    cannot be converted to integers, a ValueError is raised.

    Args:
        listing (str): A string containing the listing of day files, with each line
            formatted as "name size mtime".

    Raises:
        ValueError: If a line in the listing does not have exactly three parts or if
            the size and mtime cannot be converted to integers,
            indicating a malformed listing.

    Returns:
        list[PiFile]: A list of PiFile objects representing the valid day files
            found in the listing.
    """
    files: list[PiFile] = []
    for line in listing.splitlines():
        parts: list[str] = line.split()
        if not parts:
            continue
        name: str = Path(parts[0]).name
        if day_from_name(name) is None:
            continue
        if len(parts) != 3:
            raise ValueError(f"Malformed day-file listing: {line!r}")
        _, size_str, mtime_str = parts
        try:
            size = int(size_str)
            mtime = int(mtime_str)
        except ValueError as exc:
            raise ValueError(f"Malformed day-file listing: {line!r}") from exc
        files.append(PiFile(name=name, size=size, mtime=mtime))

    return files


def parse_pi_now(pi_now_str: str) -> datetime:
    """Parse the Raspberry Pi's current time from a string.

    The input string is expected to contain the number of seconds since the Unix epoch,
    followed by a newline character. This function converts that string into a UTC
    datetime object.

    Args:
        pi_now_str (str): A string representing the Raspberry Pi's current time in
            seconds since the Unix epoch, followed by a newline character.

    Raises:
        ValueError: If the input string cannot be converted to an integer, indicating
            that the Raspberry Pi's time is not in the expected format.

    Returns:
        datetime: A datetime object representing the Raspberry Pi's current time in UTC.
    """
    epoch_seconds_str: str = pi_now_str.strip()
    epoch_seconds: int = int(epoch_seconds_str)
    return datetime.fromtimestamp(epoch_seconds, tz=UTC)


def parse_status(text: str) -> float | None:
    """Read the logger's last success time from the status file's text.

    The status file is advisory, so anything unusable (not JSON, not an object,
    no usable last_success) gives None rather than an error.

    Args:
        text (str): The contents of .status.json.

    Returns:
        float | None: last_success as epoch seconds, or None.
    """
    try:
        status: object = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(status, dict):
        return None
    data = cast("dict[str, object]", status)

    last_success: object = data.get("last_success")
    if isinstance(last_success, bool) or not isinstance(last_success, (int, float)):
        return None
    return float(last_success)


def is_complete(day: date, pi_now: datetime) -> bool:
    """Check if a day is complete based on the current time.

    A day is considered complete if the current time is at least COMPLETION_MARGIN_S
    seconds after the end of that day.

    Args:
        day (date): The date of the day to check for completeness.
        pi_now (datetime): The current time on the Raspberry Pi.

    Returns:
        bool: True if the day is complete, False otherwise.
    """
    day_end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)
    return pi_now >= day_end + timedelta(seconds=COMPLETION_MARGIN_S)


def parse_manifest(text: str) -> Manifest:
    """Parse a manifest file.

    The manifest file is a list of files, each with a 64-character hexadecimal
    hash and a name, separated by two spaces.

    Args:
        text (str): The contents of the manifest file as a string.

    Raises:
        ValueError: If a line in the manifest does not have a valid 64-character
            hexadecimal hash or if the line is malformed.

    Returns:
        Manifest: A dictionary mapping file names to their corresponding hashes.
    """
    manifest: Manifest = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError(f"Malformed manifest line: {line!r}")
        hash_str, raw_name = match.groups()
        name = Path(raw_name).name
        manifest[name] = hash_str
    return manifest


def format_manifest(manifest: Manifest) -> str:
    """Format a manifest dictionary into a string.

    The manifest is formatted as a list of files, each with a 64-character
    hexadecimal hash and a name, separated by two spaces.

    Args:
        manifest (Manifest): A dictionary mapping file names to their
            corresponding hashes.

    Returns:
        str: The formatted manifest as a string, with each file on a new line.
    """
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(manifest.items()))


def plan_days(
    pi: PiState,
    laptop: Mapping[str, int],
    onedrive: Mapping[str, int],
) -> list[DayPlan]:
    """Plan the days for which files need to be copied.

    Takes the current state of the Raspberry Pi, the files present on the laptop, and
    the files present on OneDrive, and determines which days need to be copied to each
    location. It also checks for size mismatches between the files on the Pi and those
    on the laptop or OneDrive.

    Args:
        pi (PiState): The current state of the Raspberry Pi, including its clock, day
            files, and last success time.
        laptop (Mapping[str, int]): A mapping of file names to their sizes for files
            present on the laptop.
        onedrive (Mapping[str, int]): A mapping of file names to their sizes for files
            present on OneDrive.

    Returns:
        list[DayPlan]: A list of DayPlan objects representing the days that need to be
            copied, along with information about whether they are needed on the laptop
            or OneDrive and if there are any size mismatches.
    """
    plans: list[DayPlan] = []
    for file in pi.files:
        day = day_from_name(file.name)
        if day is None or not is_complete(day, pi.now):
            continue
        need_laptop = file.name not in laptop
        need_onedrive = file.name not in onedrive
        size_mismatch = (file.name in laptop and laptop[file.name] != file.size) or (
            file.name in onedrive and onedrive[file.name] != file.size
        )
        if not (need_laptop or need_onedrive or size_mismatch):
            continue
        plans.append(
            DayPlan(
                file=file,
                day=day,
                need_laptop=need_laptop,
                need_onedrive=need_onedrive,
                size_mismatch=size_mismatch,
            )
        )
    return sorted(plans, key=lambda plan: plan.day)


def check_host(config: Config, can_connect: CanConnect, sleep: Sleep) -> bool:
    """Return whether the Pi accepts a connection, retrying a few times.

    Args:
        config: Run settings (host, port and retry values).
        can_connect: Returns True if a TCP connection to (host, port) opens.
        sleep: Called with the number of seconds to wait between attempts.

    Returns:
        True as soon as one attempt succeeds, False if all attempts fail.
    """
    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        if can_connect(config.host, 22, CONNECTION_TIMEOUT_S):
            return True
        if attempt < CONNECT_ATTEMPTS:
            sleep(CONNECT_RETRY_WAIT_S)
    return False


def run_on_pi(
    config: Config,
    run: Runner,
    command: str,
    timeout: Seconds = SSH_TIMEOUT_S,
) -> RunOutcome:
    """Run a shell command on the Pi over ssh and return its outcome."""
    argv: list[str] = ["ssh", *SSH_OPTIONS, config.host, command]
    return run(argv, timeout)


def read_pi_state(config: Config, run: Runner) -> PiState:
    """Read the Pi's clock, day-file listing and collector status.

    Args:
        config (Config): Run settings (host and Pi log directory).
        run (Runner): runs an argv list with a timeout and returns its outcome.

    Raises:
        PiCommandError: If the clock or the listing command fails.
        ValueError: If their output is malformed.

    Returns:
        PiState: The Pi's current state
    """
    now_out = run_on_pi(config, run, "date -u +%s")
    if now_out.return_code != 0:
        msg = f"Could not read the Pi clock: {now_out.stderr.strip()}"
        raise PiCommandError(msg)

    listing_out = run_on_pi(
        config, run, f"stat -c '%n %s %Y' {config.pi_dir}/*.jsonl.gz"
    )
    if listing_out.return_code != 0:
        msg = f"Could not list the Pi's day files: {listing_out.stderr.strip()}"
        raise PiCommandError(msg)

    status_out = run_on_pi(config, run, f"cat {config.pi_dir}/.status.json")
    status_last_success = (
        parse_status(status_out.stdout) if status_out.return_code == 0 else None
    )

    return PiState(
        now=parse_pi_now(now_out.stdout),
        files=parse_listing(listing_out.stdout),
        status_last_success=status_last_success,
    )


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_copy(path: Path, expected_size: int, expected_sha256: str) -> VerifyResult:
    """Check a copied file against the size and hash reported by the Pi.

    Args:
        path: The local file to check.
        expected_size: The size in bytes the Pi reported.
        expected_sha256: The SHA-256 hex digest the Pi reported.

    Returns:
        An ok result, or a failed one saying what did not match.
    """
    try:
        actual_size = path.stat().st_size
    except FileNotFoundError:
        return VerifyResult(size_ok=False, hash_ok=False, gzip_error=None)
    if actual_size != expected_size:
        return VerifyResult(
            size_ok=False,
            hash_ok=False,
            gzip_error=None,
        )
    actual_sha256 = sha256_of(path)
    if actual_sha256 != expected_sha256:
        return VerifyResult(size_ok=True, hash_ok=False, gzip_error=None)
    return VerifyResult(size_ok=True, hash_ok=True, gzip_error=None)


def remote_hash(config: Config, run: Runner, name: str) -> Hash:
    """Get the SHA-256 hash of a file on the Pi.

    Args:
        config (Config): Run settings (host and Pi log directory).
        run (Runner): The runner to use for executing commands.
        name (str): The name of the file to hash.

    Raises:
        ValueError: If the provided name is not a valid day file name.
        PiCommandError: If the command to hash the file fails or returns
            malformed output.

    Returns:
        Hash: The SHA-256 hash of the file.
    """
    if day_from_name(name) is None:
        raise ValueError(f"Invalid day file name: {name!r}")

    command = f"nice -n 19 sha256sum {config.pi_dir}/{name}"
    outcome = run_on_pi(config, run, command, timeout=HASH_TIMEOUT_S)
    if outcome.return_code != 0:
        raise PiCommandError(
            f"Could not hash {name} on the Pi: {outcome.stderr.strip()}"
        )

    try:
        manifest = parse_manifest(outcome.stdout)
    except ValueError as exc:
        raise PiCommandError(
            f"Malformed hash output for {name!r}: {outcome.stdout!r}"
        ) from exc
    if name not in manifest:
        raise PiCommandError(f"No hash for {name!r} in output: {outcome.stdout!r}")
    return manifest[name]


def finish_copy(
    part: Path, final: Path, file: PiFile, expected_sha256: str
) -> CopyResult:
    """Verify the temporary copy and move it into place.

    Size or hash mismatches delete the temporary file and return a failed
    result. Gzip validation errors are reported but do not prevent the copy
    from being moved into place.

    Args:
        part: The temporary copy to verify.
        final: Where to move it once it passes every check.
        file: The Pi's record of the file (its expected size).
        expected_sha256: The SHA-256 hex digest the Pi reported.

    Returns:
        A "copied" result, or a "failed" one saying which check did not pass.
    """
    result = verify_copy(part, file.size, expected_sha256)
    if not result.size_ok:
        part.unlink(missing_ok=True)
        return CopyResult(
            outcome="failed",
            gzip_error=result.gzip_error,
            error=f"Size mismatch: expected {file.size}",
        )
    if not result.hash_ok:
        part.unlink(missing_ok=True)
        return CopyResult(
            outcome="failed",
            gzip_error=result.gzip_error,
            error=f"Hash mismatch: expected {expected_sha256}",
        )
    gzip_error = None
    try:
        with gzip.open(part, "rb") as f:
            while f.read(HASH_CHUNK_SIZE):
                pass
    except (OSError, EOFError, zlib.error) as e:
        gzip_error = str(e)
    part.replace(final)
    return CopyResult(outcome="copied", gzip_error=gzip_error, error=None)


def copy_to_laptop(
    config: Config, run: Runner, file: PiFile, expected_sha256: str
) -> CopyResult:
    """Copy a day file from the Pi to the laptop with scp, then verify it.

    Args:
        config: Run settings (host, Pi directory and local directory).
        run: Runs an argv list with a timeout and returns its outcome.
        file: The Pi file to copy.
        expected_sha256: The SHA-256 hex digest the Pi reported.

    Returns:
        A "copied" result, or a "failed" one if scp or verification failed.
    """
    part = config.local_dir / (file.name + TEMP_SUFFIX)
    try:
        config.local_dir.mkdir(parents=True, exist_ok=True)
        part.unlink(missing_ok=True)  # stale .part from a crashed run
        source = f"{config.host}:{config.pi_dir}/{file.name}"
        outcome: RunOutcome = run(
            ["scp", *SSH_OPTIONS, source, str(part)], SCP_TIMEOUT_S
        )
    except OSError as e:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        return CopyResult(
            outcome="failed",
            gzip_error=None,
            error=f"Failed to copy to laptop: {e}",
        )
    if outcome.return_code != 0:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        return CopyResult(
            outcome="failed",
            gzip_error=None,
            error=f"scp failed: {outcome.stderr.strip()}",
        )
    return finish_copy(part, config.local_dir / file.name, file, expected_sha256)


def copy_to_onedrive(config: Config, file: PiFile, expected_sha256: str) -> CopyResult:
    """Copy a verified day file from the laptop to OneDrive, then verify it.

    Args:
        config: Run settings (local and OneDrive directories).
        file: The Pi file whose laptop copy is to be copied.
        expected_sha256: The SHA-256 hex digest the Pi reported.

    Returns:
        A "copied" result, or a "failed" one if the copy or verification failed.
    """
    part = config.onedrive_dir / (file.name + TEMP_SUFFIX)

    final = config.onedrive_dir / file.name
    try:
        config.onedrive_dir.mkdir(parents=True, exist_ok=True)
        part.unlink(missing_ok=True)  # stale .part from a crashed run
        shutil.copyfile(config.local_dir / file.name, part)
    except OSError as e:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        return CopyResult(
            outcome="failed",
            gzip_error=None,
            error=f"Failed to copy to OneDrive: {e}",
        )
    return finish_copy(part, final, file, expected_sha256)


def pull_day(config: Config, run: Runner, plan: DayPlan) -> DayResult:
    """Copy one day file from the Pi to the laptop and OneDrive as needed.

    Args:
        config: Run settings (host, Pi directory, local directory, OneDrive directory).
        run: Runs an argv list with a timeout and returns its outcome.
        plan: The plan for the day file, indicating whether it needs to be copied to the
            laptop and/or OneDrive.

    Returns:
        A DayResult indicating the outcome of the copy operation.
    """
    try:
        expected_sha256 = remote_hash(config, run, plan.file.name)
    except PiCommandError as exc:
        return DayResult(
            day=plan.day,
            laptop="failed" if plan.need_laptop else "present",
            onedrive="skipped" if plan.need_onedrive else "present",
            gzip_error=None,
            error=str(exc),
        )
    laptop_result = (
        copy_to_laptop(config, run, plan.file, expected_sha256)
        if plan.need_laptop
        else CopyResult(outcome="present", gzip_error=None, error=None)
    )

    if not plan.need_onedrive:
        onedrive_result = CopyResult(outcome="present", gzip_error=None, error=None)
    elif laptop_result.outcome == "failed":
        onedrive_result = CopyResult(
            outcome="skipped", gzip_error=None, error=laptop_result.error
        )
    else:
        onedrive_result = copy_to_onedrive(config, plan.file, expected_sha256)

    return DayResult(
        day=plan.day,
        laptop=laptop_result.outcome,
        onedrive=onedrive_result.outcome,
        gzip_error=laptop_result.gzip_error or onedrive_result.gzip_error,
        error=laptop_result.error or onedrive_result.error,
    )


def local_sizes(dir: Path) -> dict[str, int]:
    """Map the day files in a folder to their sizes in bytes.

    Only complete day files count. In-progress ".part" files and anything else
    in the folder are ignored.

    Args:
        dir: The folder to list. It need not exist.

    Returns:
        A mapping of file name to size, empty if the folder is missing.
    """
    if not dir.is_dir():
        return {}
    return {f.name: f.stat().st_size for f in dir.glob("*.jsonl.gz") if f.is_file()}


def run_pull(
    config: Config, run: Runner, can_connect: CanConnect, sleep: Sleep
) -> RunReport:
    """Copy every completed day file the laptop or OneDrive is missing from the Pi.

    Checks that the Pi is reachable, reads its state, plans which days need
    copying and copies them one at a time, oldest first. A failed day is
    reported, not raised, so one bad day never stops the rest. Days whose
    existing copies differ in size from the Pi's are reported but never
    re-copied.

    Args:
        config: Run settings (host, Pi directory, laptop and OneDrive folders).
        run: Runs an argv list with a timeout and returns its outcome.
        can_connect: Returns True if a TCP connection to (host, port) opens.
        sleep: Called with the number of seconds to wait between connection
            attempts.

    Returns:
        A RunReport. Its host_check is "unreachable" or "ssh_failed" (with no
        results) if the Pi could not be read, otherwise "ok".
    """
    if not check_host(config, can_connect, sleep):
        return RunReport(
            host_check="unreachable",
            pi_now=None,
            results=[],
            size_mismatches=[],
            warnings=[],
        )
    try:
        pi = read_pi_state(config, run)
    except (PiCommandError, ValueError) as exc:
        return RunReport(
            host_check="ssh_failed",
            pi_now=None,
            results=[],
            size_mismatches=[],
            warnings=[str(exc)],
        )

    laptop_sizes = local_sizes(config.local_dir)
    onedrive_sizes = local_sizes(config.onedrive_dir)
    plans = plan_days(pi, laptop_sizes, onedrive_sizes)
    size_mismatches = [plan for plan in plans if plan.size_mismatch]
    to_copy = [plan for plan in plans if plan.need_laptop or plan.need_onedrive]
    # Run oldest first, sequentially
    results = [pull_day(config, run, plan) for plan in to_copy]
    warnings: list[str] = []
    if pi.status_last_success is None:
        warnings.append("Logger status file has no last_success")
    elif pi.now.timestamp() - pi.status_last_success > STALE_STATUS_LIMIT_S:
        age_minutes = int((pi.now.timestamp() - pi.status_last_success) // 60)
        warnings.append(
            f"Logger last success was {age_minutes} min before the Pi's clock"
        )
    return RunReport(
        host_check="ok",
        pi_now=pi.now,
        results=results,
        size_mismatches=size_mismatches,
        warnings=warnings,
    )


def exit_code(report: RunReport) -> int:
    """Return an exit code for a run report, suitable for sys.exit().

    The exit code is 0 if the run was successful, 1 if there were warnings or failures,
    including gzip errors, and 2 if the Pi was unreachable.

    Args:
        report (RunReport): The report to evaluate.

    Returns:
        int: The exit code.
    """
    if report.host_check != "ok":
        return EXIT_UNREACHABLE
    if report.warnings:
        return EXIT_FAILED
    if any(
        result.laptop == "failed" or result.onedrive == "failed"
        for result in report.results
    ):
        return EXIT_FAILED
    if any(result.gzip_error is not None for result in report.results):
        return EXIT_FAILED
    if report.size_mismatches:
        return EXIT_FAILED
    return EXIT_OK
