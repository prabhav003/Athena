"""Fetch current Yahoo Finance fundamental snapshots, not historical filings."""

from pathlib import Path

import pandas as pd
import yfinance as yf


_FIELDS = ["pe_trailing", "pb_ratio", "roe", "debt_to_equity"]


def fetch_current_fundamental_snapshot(
    tickers: list[str], cache_path: str | None = None, refresh: bool = False,
) -> pd.DataFrame:
    """Return Yahoo's current ``info`` snapshot indexed by (snapshot_date, ticker).

    The date records when the snapshot was fetched. It is not a filing date or
    historical availability date. These values must not be backfilled into
    historical signals or represented as point-in-time fundamentals.
    """
    path = Path(cache_path) if cache_path else None
    if path and path.exists() and not refresh:
        cached = pd.read_parquet(path)
        if (isinstance(cached.index, pd.MultiIndex)
                and "snapshot_type" in cached.columns
                and set(tickers).issubset(set(cached.index.get_level_values("ticker")))):
            selected = cached.loc[cached.index.get_level_values("ticker").isin(tickers)]
            if selected["snapshot_type"].eq("current_yahoo_snapshot").all():
                return selected

    fetched_on = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    rows = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        rows.append({
            "snapshot_date": fetched_on,
            "ticker": ticker,
            "pe_trailing": info.get("trailingPE"),
            "pb_ratio": info.get("priceToBook"),
            "roe": info.get("returnOnEquity"),
            "debt_to_equity": info.get("debtToEquity"),
            "snapshot_type": "current_yahoo_snapshot",
        })
    if not rows:
        empty_index = pd.MultiIndex.from_arrays([[], []], names=["snapshot_date", "ticker"])
        return pd.DataFrame(columns=[*_FIELDS, "snapshot_type"], index=empty_index)
    snapshot = pd.DataFrame(rows).set_index(["snapshot_date", "ticker"]).sort_index()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.to_parquet(path)
    return snapshot
