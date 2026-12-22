"""Where things live in the repository, so scripts don't each work it out."""

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]  # paths.py -> rebalance -> src -> repo
CONFIG: Path = ROOT / "config"
DATA: Path = ROOT / "data"
RAW_TRIPS: Path = DATA / "raw" / "trips"
LIVE: Path = DATA / "live"
INTERIM: Path = DATA / "interim"
PROCESSED: Path = DATA / "processed"
OUTPUTS: Path = ROOT / "outputs"
TRIPS_PARQUET: Path = PROCESSED / "trips.parquet"
