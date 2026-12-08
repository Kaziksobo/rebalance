import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rebalance.logger.pull import (
    Argv,
    Config,
    Host,
    Port,
    RunOutcome,
    RunReport,
    exit_code,
    run_pull,
)
from rebalance.paths import CONFIG, DATA


def real_runner(argv: Argv, timeout: float) -> RunOutcome:
    try:
        ran = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return RunOutcome(124, "", f"timed out after {timeout}s")
    except OSError as exc:
        return RunOutcome(127, "", str(exc))
    return RunOutcome(ran.returncode, ran.stdout, ran.stderr)


def real_can_connect(host: Host, port: Port, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class PullSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    host: str = Field(min_length=1)
    pi_dir: str = Field(min_length=1)
    onedrive_dir: str = Field(min_length=1)


def load_config() -> Config:
    path = CONFIG / "pull.toml"
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        settings = PullSettings.model_validate(raw)
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc

    onedrive_dir = Path(settings.onedrive_dir).expanduser()
    if not onedrive_dir.parent.is_dir():
        raise SystemExit(
            f"{onedrive_dir.parent} does not exist, "
            "check onedrive_dir in config/pull.toml"
        )

    return Config(
        host=settings.host,
        pi_dir=settings.pi_dir,
        local_dir=DATA / "live",
        onedrive_dir=onedrive_dir,
    )


def print_report(report: RunReport) -> None:
    print(f"Host check: {report.host_check}")

    if report.pi_now is not None:
        print(f"Pi time: {report.pi_now}")

    copied_days = 0
    failed_days = 0
    damaged_days = 0
    for result in report.results:
        line = f"{result.day}: laptop {result.laptop}, onedrive {result.onedrive}"
        if result.error:
            line += f" - {result.error}"
        if result.gzip_error:
            line += f" - gzip error: {result.gzip_error}"
            damaged_days += 1
        print(line)
        if result.laptop == "copied" or result.onedrive == "copied":
            copied_days += 1
        if result.laptop == "failed" or result.onedrive == "failed":
            failed_days += 1

    for plan in report.size_mismatches:
        print(f"Size mismatch: {plan.file.name} (Pi: {plan.file.size})")
    for warning in report.warnings:
        print(f"Warning: {warning}")

    print(f"Copied {copied_days} day(s), {failed_days} failed, {damaged_days} damaged")


def main() -> int:
    config = load_config()
    report = run_pull(config, real_runner, real_can_connect, time.sleep)
    print_report(report)
    return exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
