"""Shared "find a (vec1, vec2) row" helpers for the vis/ plotting modules.

Every metric table (cosine-sim, dot-prod, ...) is keyed by an unordered pair
of vector names in columns "vec1"/"vec2", so a lookup has to try both column
orders. This one primitive backs the handful of call sites that used to
reimplement it with slightly different fallback conventions.
"""

import pandas as pd


def find_row(df: pd.DataFrame, anchor: str, other: str) -> pd.Series | None:
    """Row for the (anchor, other) pair, trying both column orders.

    Returns the matching pandas Series, or None if neither order is present.
    """
    row = df[(df["vec1"] == anchor) & (df["vec2"] == other)]
    if row.empty:
        row = df[(df["vec1"] == other) & (df["vec2"] == anchor)]
    return None if row.empty else row.iloc[0]


def lookup_value(
    df: pd.DataFrame, anchor: str, other: str, value_col: str, default: float = 0.0
) -> float:
    """Single value for the (anchor, other) pair, or `default` if absent."""
    row = find_row(df, anchor, other)
    return default if row is None else float(row[value_col])


def lookup_mean_std(
    df: pd.DataFrame | None,
    anchor: str,
    other: str,
    mean_col: str = "mean",
    std_col: str = "std",
    default_mean: float = 0.0,
) -> tuple[float, float]:
    """(mean, std) for the (anchor, other) pair in an aggregated table.

    `df` may be None (table missing on disk). std is NaN when only one run
    was aggregated (pandas ddof=1); that's treated as 0 so error bars and
    ylim padding stay finite. Returns `(default_mean, 0.0)` if the table is
    missing or the pair isn't present.
    """
    if df is None:
        return default_mean, 0.0
    row = find_row(df, anchor, other)
    if row is None:
        return default_mean, 0.0
    std = row[std_col]
    return float(row[mean_col]), float(0.0 if pd.isna(std) else std)
