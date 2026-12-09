"""Fundamental snapshots with conservative point-in-time availability lags."""

from pathlib import Path

import pandas as pd
import yfinance as yf


def fetch_point_in_time_fundamentals(
    tickers: list[str], trading_dates: pd.DatetimeIndex, reporting_lag_days: int = 45,
    cache_path: str | None = None, refresh: bool = False,
) -> pd.DataFrame:
    """Fetch current free ratios and make them available only after the lag.

    Yahoo's current ``info`` snapshot is not historical fundamentals. This
    function therefore exposes it only at the latest date minus the lag and
    forward-fills from there; it must not be treated as a historical filing feed.
    """
    path = Path(cache_path) if cache_path else None
    if path and path.exists() and not refresh:
        cached = pd.read_parquet(path)
        if isinstance(cached.index, pd.MultiIndex):
            cached_tickers = set(cached.index.get_level_values("ticker"))
            if set(tickers).issubset(cached_tickers):
                return cached.loc[cached.index.get_level_values("ticker").isin(tickers)]
    dates = pd.DatetimeIndex(trading_dates)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dates = dates.sort_values().unique()
    names = ["pe_trailing", "pb_ratio", "roe", "debt_to_equity"]
    if not len(dates) or not tickers:
        return pd.DataFrame(columns=names, index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
    effective = dates[-1] - pd.Timedelta(days=reporting_lag_days)
    rows = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        rows.append({"date": effective, "ticker": ticker,
                     "pe_trailing": info.get("trailingPE"), "pb_ratio": info.get("priceToBook"),
                     "roe": info.get("returnOnEquity"), "debt_to_equity": info.get("debtToEquity")})
    snapshots = pd.DataFrame(rows).set_index(["date", "ticker"])
    pieces = []
    for ticker in tickers:
        one = snapshots.xs(ticker, level="ticker").sort_index()
        one = one.reindex(dates, method="ffill")
        one["ticker"] = ticker
        pieces.append(one)
    aligned = pd.concat(pieces, keys=tickers, names=["ticker", "date"])
    aligned = aligned.reorder_levels(["date", "ticker"]).sort_index()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        aligned.to_parquet(path)
    return aligned
