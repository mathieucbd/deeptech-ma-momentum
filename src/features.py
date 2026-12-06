"""Monthly deal-flow features per ETF.

Every feature at month t is built from deals announced in month t or earlier, so it is
known at the end of month t. Multi-month windows are trailing sums ending at t.

The first version used calendar 3- and 6-month buckets labelled at their first month.
Joined onto monthly rows, the bucket starting in October carried October to December
deals on the October row: up to 2 (3mo) or 5 (6mo) months of look-ahead.
"""

import polars as pl


def sector_wide_to_ticker_long(
    df_wide: pl.DataFrame, sector_ticker: dict[str, str], value_name: str
) -> pl.DataFrame:
    """Wide monthly table (Date + one column per sector) -> long (Date, Ticker, value).

    Sectors that map to the same ETF are summed (XLB proxies two sectors).
    """
    return (
        df_wide.unpivot(
            index="Date", on=list(sector_ticker), variable_name="sector", value_name=value_name
        )
        .with_columns(pl.col("sector").replace_strict(sector_ticker).alias("Ticker"))
        .group_by("Date", "Ticker")
        .agg(pl.col(value_name).sum())
        .sort("Ticker", "Date")
    )


def add_trailing_sums(df_long: pl.DataFrame, value_col: str, windows: list[int]) -> pl.DataFrame:
    """Add `{value_col}_{w}mo` = sum of value_col over months t-w+1..t, per Ticker.

    The first w-1 months of each ticker are null (incomplete window). The monthly
    panel must be contiguous: a missing month would silently widen the window.
    """
    gaps = (
        df_long.sort("Ticker", "Date")
        .with_columns(pl.col("Date").dt.offset_by("1mo").shift(1).over("Ticker").alias("expected"))
        .filter(pl.col("expected").is_not_null() & (pl.col("expected") != pl.col("Date")))
    )
    if gaps.height > 0:
        raise ValueError(f"monthly panel has gaps, first rows:\n{gaps.head()}")

    return df_long.sort("Ticker", "Date").with_columns(
        pl.col(value_col).rolling_sum(window_size=w).over("Ticker").alias(f"{value_col}_{w}mo")
        for w in windows
    )


def zscore_over_ticker(col: str) -> pl.Expr:
    """Per-ticker z-score over the full sample (0 when the series is constant).

    Full-sample mean and std use future observations. This does not change a Granger
    F-test (affine transform of x), but would leak into any pooled ML model.
    """
    mean = pl.col(col).mean().over("Ticker")
    std = pl.col(col).std().over("Ticker")
    return pl.when(std == 0.0).then(0.0).otherwise((pl.col(col) - mean) / std)
