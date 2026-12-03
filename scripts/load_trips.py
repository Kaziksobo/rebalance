from datetime import UTC, datetime
from pathlib import Path

from rebalance.trips.loader import load_trips
from rebalance.trips.schema import PerFileReportRow

ROOT: Path = Path(__file__).resolve().parents[1]

RAW_TRIPS: Path = ROOT / "data" / "raw" / "trips"
PROCESSED_FOLDER: Path = ROOT / "data" / "processed"
OUTPUT_PARQUET: Path = PROCESSED_FOLDER / "trips.parquet"

if __name__ == "__main__":
    folder = RAW_TRIPS
    trips_df, per_file_report_rows, changes_report_df = load_trips(folder)
    trips_df.write_parquet(OUTPUT_PARQUET, compression="snappy")

    per_file_report_path = (
        PROCESSED_FOLDER
        / f"per_file_report_{datetime.now(tz=UTC).strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    )
    changes_report_path = (
        PROCESSED_FOLDER
        / f"changes_report_{datetime.now(tz=UTC).strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    )

    column_names = PerFileReportRow._fields
    with per_file_report_path.open("w", encoding="utf-8") as f:
        f.write(",".join(column_names) + "\n")
        for row in per_file_report_rows:
            f.write(",".join(str(getattr(row, col)) for col in column_names) + "\n")

    changes_report_df.write_csv(changes_report_path)
