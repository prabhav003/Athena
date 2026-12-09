"""Free market data ingestion, Parquet caching, and bar construction."""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_OHLCV = ["open", "high", "low", "close", "volume"]


def _download_frame(tickers: list[str], period: str, interval: str) -> pd.DataFrame:
    raw = yf.download(
        tickers=tickers, period=period, interval=interval, auto_adjust=True,
        group_by="ticker", threads=True, progress=False, timeout=30,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]), columns=_OHLCV)

    frames = []
    for ticker in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = raw.columns.get_level_values(0)
            level1 = raw.columns.get_level_values(1)
            if ticker in level0:
                one = raw[ticker].copy()
            elif ticker in level1:
                one = raw.xs(ticker, axis=1, level=1).copy()
            else:
                continue
        else:
            if len(tickers) != 1:
                continue
            one = raw.copy()
        one.columns = [str(c).lower().replace(" ", "_") for c in one.columns]
        if not set(_OHLCV).issubset(one.columns):
            continue
        one = one[_OHLCV].dropna(how="all")
        idx = pd.DatetimeIndex(pd.to_datetime(one.index))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        one.index = idx
        one.index.name = "date"
        one["ticker"] = ticker
        frames.append(one.reset_index().set_index(["date", "ticker"]))
    if not frames:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]), columns=_OHLCV)
    return pd.concat(frames).sort_index()[_OHLCV]


def fetch_ohlcv(
    tickers: list[str], period: str = "3y", cache_path: str | None = None,
    refresh: bool = False, interval: str = "1d",
) -> pd.DataFrame:
    """Return OHLCV indexed by (date, ticker); refresh merges new rows with cache.

    With no cache hit, a full period is downloaded. On refresh, cached rows are
    retained and overlapping provider rows replace them (corporate-action updates).
    """
    path = Path(cache_path) if cache_path else None
    period_years = {"1y": 1, "2y": 2, "3y": 3, "5y": 5}
    start_date = None
    if period in period_years:
        start_date = pd.Timestamp.now().normalize() - pd.DateOffset(years=period_years[period])
    cached = None
    if path and path.exists():
        cached = pd.read_parquet(path)
        if isinstance(cached.index, pd.MultiIndex) and not refresh:
            available = set(cached.index.get_level_values("ticker"))
            enough_history = start_date is None or all(
                cached.xs(ticker, level="ticker").index.min() <= start_date
                for ticker in tickers if ticker in available
            )
            if set(tickers).issubset(available) and enough_history:
                selected = cached.loc[cached.index.get_level_values("ticker").isin(tickers)].sort_index()
                if start_date is not None:
                    selected = selected.loc[selected.index.get_level_values("date") >= start_date]
                return selected
    downloaded = _download_frame(tickers, period, interval)
    if cached is not None and not cached.empty:
        downloaded = pd.concat([cached, downloaded])
        downloaded = downloaded.loc[~downloaded.index.duplicated(keep="last")].sort_index()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        downloaded.to_parquet(path)
    if start_date is not None:
        downloaded = downloaded.loc[downloaded.index.get_level_values("date") >= start_date]
    return downloaded


def build_regular_bars(df_single: pd.DataFrame, bar_type: str = "time", n_bars: int = 60) -> pd.DataFrame:
    """Build time, volume, or dollar bars from daily OHLCV observations."""
    if bar_type not in {"time", "volume", "dollar"}:
        raise ValueError("bar_type must be 'time', 'volume', or 'dollar'")
    required = set(_OHLCV)
    if not required.issubset(df_single.columns):
        raise ValueError(f"input must contain {sorted(required)}")
    df = df_single.dropna(subset=["close", "volume"]).copy()
    if df.empty or bar_type == "time":
        return df
    if n_bars < 1:
        raise ValueError("n_bars must be at least 1")
    df["dollar_vol"] = df["close"] * df["volume"]
    metric = "volume" if bar_type == "volume" else "dollar_vol"
    df = df.loc[df[metric] > 0]
    if df.empty:
        return df
    bucket_size = df[metric].sum() / min(n_bars, len(df))
    bucket_id = np.floor((df[metric].cumsum() - 1e-12) / bucket_size).astype(int)
    bars = df.groupby(bucket_id).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), dollar_vol=("dollar_vol", "sum"),
        end_date=("close", lambda values: values.index[-1]),
    )
    bars.index = pd.DatetimeIndex(bars.pop("end_date"))
    bars.index.name = df.index.name or "date"
    bars["vwap"] = np.where(bars["volume"] > 0, bars["dollar_vol"] / bars["volume"], bars["close"])
    return bars
