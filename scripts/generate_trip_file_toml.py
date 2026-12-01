import re
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
RAW_TRIPS: Path = ROOT / "data" / "raw" / "trips"
SOURCES: Path = RAW_TRIPS / "SOURCES.toml"
BASE_URL = "https://cycling.data.tfl.gov.uk/usage-stats/"

Entry = dict[str, str | date]

RAW_TRIPS.mkdir(parents=True, exist_ok=True)


def load_entries(path: Path) -> dict[str, Entry]:
    if not path.exists():
        path.write_text("", encoding="utf-8")
        return {}

    with path.open("rb") as f:
        return {e["name"]: e for e in tomllib.load(f).get("file", [])}


def new_entry(csv: Path) -> Entry:
    return {
        "name": csv.name,
        "url": BASE_URL + csv.name,
        "downloaded": datetime.now(tz=UTC).date(),
    }


def file_number(entry: Entry) -> int:
    match = re.match(r"\d+", str(entry["name"]))
    return int(match.group()) if match else -1


def render(entries: list[Entry]) -> str:
    return "\n".join(
        f'[[file]]\nname = "{e["name"]}"\nurl = "{e["url"]}"\n'
        f"downloaded = {e['downloaded']}\n"
        for e in sorted(entries, key=file_number)
    )


entries = load_entries(SOURCES)
for csv in sorted(RAW_TRIPS.glob("*.csv")):
    entries.setdefault(csv.name, new_entry(csv))

SOURCES.write_text(render(list(entries.values())), encoding="utf-8")
