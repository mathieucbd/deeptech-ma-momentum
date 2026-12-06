"""Monthly adjusted closes from Yahoo Finance."""

import sys

import pandas as pd
import polars as pl
import yfinance as yf

BENCHMARK_TICKER = "^GSPC"


def get_historical_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    interval: str = "1mo",
) -> pl.DataFrame:
    """
    Downloads historical adjusted closing prices for a list of tickers.
    A ticker launched after start_date starts at its first available date.

    Args:
        tickers: List of ticker strings (e.g., ['ARKG', 'QTUM']).
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).
        interval: Data frequency (e.g., '1wk' for weekly, '1mo' for monthly).

    Returns:
        A Polars DataFrame containing the 'Date', 'Ticker', and 'Adj_Close'.
    """

    print(f"Fetching {interval} data for {len(tickers)} tickers...")

    try:
        # Tickers without data for part of the range get NA values there.
        data: pd.DataFrame = yf.download(
            tickers=tickers,
            start=start_date,
            end=end_date,
            interval=interval,
            group_by="ticker",
            auto_adjust=False,
            progress=False,
        )
    except Exception as e:
        print(f"ERROR: Failed to download data from Yahoo Finance: {e}")
        return pl.DataFrame({"Date": [], "Ticker": [], "Adj_Close": []})

    if len(tickers) == 1:
        df_long = data[["Adj Close"]].copy()
        df_long.columns = ["Adj_Close"]
        df_long["Ticker"] = tickers[0]
        df_long = df_long.reset_index()

    else:
        # Columns are a (ticker, field) MultiIndex: keep Adj Close, then go long.
        df_adj_close = data.loc[:, (slice(None), "Adj Close")]
        df_adj_close.columns = df_adj_close.columns.get_level_values(0)
        df_long = df_adj_close.stack().reset_index()
        df_long.columns = ["Date", "Ticker", "Adj_Close"]

    df_pl = pl.from_pandas(df_long)

    df_pl = df_pl.with_columns(
        pl.col("Date").cast(pl.Date),
        pl.col("Adj_Close").cast(pl.Float64),
        pl.col("Ticker").cast(pl.Utf8),
    )

    # Rows before a fund's launch have no price.
    df_pl = df_pl.drop_nulls(subset=["Adj_Close"])

    print(f"✓ Fetched {len(df_pl):,} market data points.")

    if not df_pl.is_empty():
        min_dates = df_pl.group_by("Ticker").agg(pl.col("Date").min().alias("Effective_Start_Date"))
        print("\nEffective Start Dates per Ticker (May differ from requested start_date):")
        print(min_dates.sort("Effective_Start_Date").to_pandas().to_markdown(index=False))

    return df_pl


if __name__ == "__main__":
    start = "2018-01-01"
    end = "2023-12-31"
    tickers = ["SOXX", "TMET", BENCHMARK_TICKER]

    market_data_test = get_historical_prices(tickers, start, end)

    if market_data_test.is_empty():
        sys.exit("Market data retrieval failed.")
    else:
        print("Market data retrieval successful.")
