"""Market-data retrieval and validation."""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_prices(
    asset_a: str,
    asset_b: str,
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices for two tickers and return clean columns."""
    tickers = [asset_a.upper().strip(), asset_b.upper().strip()]
    if not all(tickers) or tickers[0] == tickers[1]:
        raise ValueError("Provide two distinct, non-empty ticker symbols.")

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=False,
    )
    if raw.empty:
        raise ValueError("No market data returned. Check tickers and date range.")

    # yfinance may return either single-level or MultiIndex columns.
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise ValueError("Downloaded data does not contain adjusted close prices.")
    else:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]

    prices = prices.rename(columns={c: str(c).upper() for c in prices.columns})
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Missing price series for: {', '.join(missing)}")

    prices = prices[tickers].apply(pd.to_numeric, errors="coerce").dropna()
    prices = prices[(prices > 0).all(axis=1)]
    if len(prices) < 60:
        raise ValueError("At least 60 overlapping daily observations are required.")
    return prices
