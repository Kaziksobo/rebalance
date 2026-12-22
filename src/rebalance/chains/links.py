"""Link each bike's consecutive trips, then derive breaks, chains and the report.

Takes the cleaned trips frame (TRIP_SCHEMA), adds minutes since EPOCH, links each trip
to the same bike's previous trip (TRIP_LINK_SCHEMA) and classifies the pair as
consistent, break or overlap. Breaks, chains, the quality report and the summary are
all derived from those links. The pair rules and invariants are in schema.py.
"""

import polars as pl

from rebalance.chains.schema import (
    BREAK_SCHEMA,
    CHAIN_SCHEMA,
    EPOCH,
    GAP_CLASS,
    PAIR_KIND,
    TRIP_LINK_SCHEMA,
    ModelReportRow,
    QualityReportRow,
    SummaryReportRow,
)
from rebalance.trips.schema import TRIP_SCHEMA

# The order of a bike's trips. Trips that start in the same minute are ordered by end
# minute (the shorter one first), then by trip_id so the order is deterministic.
# pair_trips and build_chains must sort the same way: if they disagree, the chain
# boundaries land on the wrong trips and no invariant fails.
TRIP_ORDER = ["bike_id", "start_minute", "end_minute", "trip_id"]


def add_minutes(trip: pl.DataFrame) -> pl.DataFrame:
    """Add start_minute and end_minute columns to a trip DataFrame.

    Args:
        trip (pl.DataFrame): A DataFrame with the TRIP_SCHEMA.

    Returns:
        pl.DataFrame: The same DataFrame with start_minute and end_minute columns added
    """

    def minutes(col: str) -> pl.Expr:
        return (
            (pl.col(col) - pl.lit(EPOCH)).dt.total_microseconds() // 60_000_000
        ).cast(pl.Int32)

    return trip.with_columns(
        start_minute=minutes("start_time"),
        end_minute=minutes("end_time"),
    )


def pair_trips(trips: pl.DataFrame) -> pl.DataFrame:
    """Link each trip to the same bike's previous trip, and classify the pair.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA, with minutes added.

    Returns:
        pl.DataFrame: A DataFrame with the TRIP_LINK_SCHEMA.
    """
    expected_schema = pl.Schema(
        {**TRIP_SCHEMA, "start_minute": pl.Int32, "end_minute": pl.Int32}
    )
    assert trips.schema == expected_schema, (
        "Input trips DataFrame does not match the expected schema"
    )

    sorted_trips = trips.sort(TRIP_ORDER)
    linked = sorted_trips.with_columns(
        previous_trip_id=pl.col("trip_id").shift(1).over("bike_id"),
        parked_minute=pl.col("end_minute").shift(1).over("bike_id"),
        from_station_id=pl.col("end_station_id").shift(1).over("bike_id"),
    ).filter(pl.col("previous_trip_id").is_not_null())
    linked = linked.rename(
        {
            "trip_id": "next_trip_id",
            "start_minute": "taken_minute",
            "start_station_id": "to_station_id",
        }
    )
    linked = linked.with_columns(
        pair_kind=pl.when(pl.col("taken_minute") < pl.col("parked_minute"))
        .then(pl.lit("overlap"))
        .when(pl.col("from_station_id") == pl.col("to_station_id"))
        .then(pl.lit("consistent"))
        .otherwise(pl.lit("break"))
        .cast(PAIR_KIND)
    )

    day_diff = pl.col("taken_minute") // 1440 - pl.col("parked_minute") // 1440
    linked = linked.with_columns(
        gap_class=pl.when(pl.col("pair_kind") == "overlap")
        .then(None)
        .when(day_diff == 0)
        .then(pl.lit("same_day"))
        .when(day_diff == 1)
        .then(pl.lit("overnight"))
        .otherwise(pl.lit("two_or_more_days"))
        .cast(GAP_CLASS)
    )

    linked = linked.select(list(TRIP_LINK_SCHEMA))

    assert linked.schema == TRIP_LINK_SCHEMA, (
        "Output linked DataFrame does not match the expected schema"
    )

    return linked


def build_breaks(trip_links: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of breaks from a DataFrame of trip links.

    Args:
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the BREAK_SCHEMA.
    """
    assert trip_links.schema == TRIP_LINK_SCHEMA, (
        "Input trip_links DataFrame does not match the expected schema"
    )

    breaks = trip_links.filter(pl.col("pair_kind") == "break").select(
        list(BREAK_SCHEMA)
    )

    assert breaks.schema == BREAK_SCHEMA, (
        "Output breaks DataFrame does not match the expected schema"
    )

    return breaks


def build_chains(trips: pl.DataFrame, trip_links: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of chains from a DataFrame of trip links.

    A trip starts a new chain if it is a bike's first trip, or if the link into it
    isn't consistent. Breaks and overlaps both end a chain, therefore
    n_chains == n_bikes + n_breaks + n_overlaps.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA with minutes added.
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the CHAIN_SCHEMA.
    """
    expected_schema = pl.Schema(
        {**TRIP_SCHEMA, "start_minute": pl.Int32, "end_minute": pl.Int32}
    )
    assert trips.schema == expected_schema, (
        "Input trips DataFrame does not match the expected schema"
    )

    sorted_trips = trips.sort(TRIP_ORDER)

    linked = sorted_trips.join(
        trip_links,
        left_on="trip_id",
        right_on="next_trip_id",
        how="left",
    )

    is_start = pl.col("pair_kind").is_null() | (pl.col("pair_kind") != "consistent")
    chain_id = is_start.cast(pl.Int64).cum_sum()

    chains = (
        linked.with_columns(chain_id=chain_id)
        .group_by("chain_id", maintain_order=True)
        .agg(
            pl.first("bike_id").alias("bike_id"),
            pl.first("trip_id").alias("first_trip_id"),
            pl.last("trip_id").alias("last_trip_id"),
            pl.len().cast(pl.Int32).alias("n_trips"),
            pl.first("start_minute").alias("start_minute"),
            pl.last("end_minute").alias("end_minute"),
            pl.first("start_station_id").alias("first_station_id"),
            pl.last("end_station_id").alias("last_station_id"),
        )
        .select(list(CHAIN_SCHEMA))
    )

    assert chains.schema == CHAIN_SCHEMA, (
        "Output chains DataFrame does not match the expected schema"
    )

    return chains


def quality_report(trip_links: pl.DataFrame) -> list[QualityReportRow]:
    """Build a quality report from a DataFrame of trip links.

    Args:
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        list[QualityReportRow]: A list of QualityReportRow named tuples.
    """
    assert trip_links.schema == TRIP_LINK_SCHEMA, (
        "Input trip_links DataFrame does not match the expected schema"
    )
    counts = {
        gap_class: (pairs, breaks)
        for gap_class, pairs, breaks in trip_links.filter(
            pl.col("pair_kind") != "overlap"
        )
        .group_by("gap_class")
        .agg(
            pairs=pl.len(),
            breaks=(pl.col("pair_kind") == "break").sum().cast(pl.Int32),
        )
        .iter_rows()
    }
    gap_classes = ("same_day", "overnight", "two_or_more_days")
    return [
        QualityReportRow(gap_class, *counts.get(gap_class, (0, 0)))
        for gap_class in gap_classes
    ]


def model_report(trip_links: pl.DataFrame) -> list[ModelReportRow]:
    """Build a model report from a DataFrame of trip links.

    Args:
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        list[ModelReportRow]: A list of ModelReportRow named tuples.
    """
    assert trip_links.schema == TRIP_LINK_SCHEMA, (
        "Input trip_links DataFrame does not match the expected schema"
    )
    # drop overlaps, count pairs and breaks.
    counts = (
        trip_links.filter(pl.col("pair_kind") != "overlap")
        .group_by(["bike_model", "gap_class"])
        .agg(
            pairs=pl.len().cast(pl.Int32),
            breaks=(pl.col("pair_kind") == "break").sum().cast(pl.Int32),
        )
        .sort(["bike_model", "gap_class"])
    )

    return [
        ModelReportRow(bike_model, gap_class, pairs, breaks)
        for bike_model, gap_class, pairs, breaks in counts.iter_rows()
    ]


def summarise(trips: pl.DataFrame, trip_links: pl.DataFrame) -> SummaryReportRow:
    """Summarise the trips and trip links into a single report row.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA with minutes added.
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        SummaryReportRow: A named tuple summarising the data.
    """
    expected_schema = pl.Schema(
        {**TRIP_SCHEMA, "start_minute": pl.Int32, "end_minute": pl.Int32}
    )
    assert trips.schema == expected_schema, (
        "Input trips DataFrame does not match the expected schema"
    )
    assert trip_links.schema == TRIP_LINK_SCHEMA, (
        "Input trip_links DataFrame does not match the expected schema"
    )

    n_trips = trips.height
    n_bikes = trips["bike_id"].n_unique()
    n_pairs = trip_links.height
    n_overlaps = trip_links.filter(pl.col("pair_kind") == "overlap").height
    n_breaks = trip_links.filter(pl.col("pair_kind") == "break").height

    return SummaryReportRow(
        n_trips=n_trips,
        n_bikes=n_bikes,
        n_pairs=n_pairs,
        n_overlaps=n_overlaps,
        n_breaks=n_breaks,
    )
