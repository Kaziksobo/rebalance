"""Link each bike's consecutive trips, then derive breaks, chains and the report.

Takes the cleaned trips frame (TRIP_SCHEMA), adds minutes since EPOCH, links each trip
to the same bike's previous trip (TRIP_LINK_SCHEMA) and classifies the pair as
consistent, break or overlap. Breaks, chains, the quality report and the summary are
all derived from those links. The pair rules and invariants are in schema.py.
"""

import polars as pl

from rebalance.chains.schema import QualityReportRow, SummaryReportRow


def add_minutes(trip: pl.DataFrame) -> pl.DataFrame:
    """Add start_minute and end_minute columns to a trip DataFrame.

    Args:
        trip (pl.DataFrame): A DataFrame with the TRIP_SCHEMA.

    Returns:
        pl.DataFrame: The same DataFrame with start_minute and end_minute columns added
    """
    raise NotImplementedError


def pair_trips(trips: pl.DataFrame) -> pl.DataFrame:
    """Link each trip to the same bike's previous trip, and classify the pair.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA, with minutes added.

    Returns:
        pl.DataFrame: A DataFrame with the TRIP_LINK_SCHEMA.
    """
    raise NotImplementedError


def build_breaks(trip_links: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of breaks from a DataFrame of trip links.

    Args:
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the BREAK_SCHEMA.
    """
    raise NotImplementedError


def build_chains(trips: pl.DataFrame, trip_links: pl.DataFrame) -> pl.DataFrame:
    """Build a DataFrame of chains from a DataFrame of trip links.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA.
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        pl.DataFrame: A DataFrame with the CHAIN_SCHEMA.
    """
    raise NotImplementedError


def quality_report(trip_links: pl.DataFrame) -> list[QualityReportRow]:
    """Build a quality report from a DataFrame of trip links.

    Args:
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        list[QualityReportRow]: A list of QualityReportRow named tuples.
    """
    raise NotImplementedError


def summarise(trips: pl.DataFrame, trip_links: pl.DataFrame) -> SummaryReportRow:
    """Summarise the trips and trip links into a single report row.

    Args:
        trips (pl.DataFrame): A DataFrame with the TRIP_SCHEMA.
        trip_links (pl.DataFrame): A DataFrame with the TRIP_LINK_SCHEMA.

    Returns:
        SummaryReportRow: A named tuple summarising the data.
    """
    raise NotImplementedError
